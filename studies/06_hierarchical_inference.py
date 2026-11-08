"""
Step 6: hierarchical prior for nu_max / Delta nu -- fitting, recovery and scaling.

Inputs: data/hier_grids.pkl (05_hierarchical_likelihood_grids.py): 2D seismic-template likelihood grids for 3600
toy luminous giants (5 latitudes x S/N 2, 4, 8).

Figures:
  h02_alias_selection   likelihood modes vs the Gaia-predicted nu_max, before / after fitting
  h03_star_fits         four stars: light curve + GP fit, likelihood / priors / posterior
  h04_convergence       EM, PX-EM, SQUAREM, L-BFGS: log posterior gap and parameters vs passes
  h05_corner            MCMC posteriors of the hyperparameters, with and without anchors
  h06_recovery          nu_max and Delta nu recovery by sky region, for four priors
  h07_calibration       coverage of posterior intervals
  h08_scaling           subsample size, compression, online EM, cost per pass
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import pickle
import time

import celerite2
import matplotlib.pyplot as plt
import numpy as np

from gaia_asteroseismology.conventions import per_day_to_microhertz
from gaia_asteroseismology.paths import DATA, FIGURES, save_numbers
from gaia_asteroseismology.plotting import COLORS, apply_style
from gaia_asteroseismology.population_inference.expectation_maximization import (
    batch_slices,
    e_step,
    log_marginal_likelihood,
    run_em,
    run_online_em,
    run_px_em,
    run_squarem,
)
from gaia_asteroseismology.population_inference.gradient_optimization import (
    run_lbfgs,
    value_and_grad,
)
from gaia_asteroseismology.population_inference.hierarchical_model import (
    HYPERPARAMETER_LABELS,
    SIG_L,
    SIG_OUT,
    Hyperparameters,
    from_theta,
    log_posterior,
    reference_hyperparameters,
    simulate_physics,
    to_theta,
)
from gaia_asteroseismology.population_inference.likelihood_compression import (
    compress,
    grid_components,
    pad,
)
from gaia_asteroseismology.population_inference.scaling_relations import B0, A
from gaia_asteroseismology.star_inference.frequency_grid import frequency_grid
from gaia_asteroseismology.stars.solar_like import solar_like_kernel
from gaia_asteroseismology.validation.recovery_metrics import numax_recovered

apply_style()
rng = np.random.default_rng(2026)
num = {}
REG = {0.0: ("Ecliptic", "Ecl"), 20.0: ("Mid latitude", "Mid"), 45.0: ("Coverage ridge", "Ridge"),
       70.0: ("High latitude", "High"), -85.0: ("LMC-like cap", "Cap")}
QS = (8.0, 40.0)

CACHE_FILE = DATA / "hier_cache.pkl"


def to_plain(obj):
    """Caches hold only plain types, so moving or renaming a class never breaks them.

    A ``Hyperparameters`` is stored as ``{"psi_vector": psi.vec()}``; dicts, lists and tuples are walked.
    """
    if isinstance(obj, Hyperparameters):
        return {"psi_vector": obj.vec()}
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_plain(v) for v in obj)
    return obj


def from_plain(obj):
    """Inverse of ``to_plain``."""
    if isinstance(obj, dict):
        if obj.keys() == {"psi_vector"}:
            return Hyperparameters.from_vec(obj["psi_vector"])
        return {k: from_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(from_plain(v) for v in obj)
    return obj


CACHE = from_plain(pickle.loads(CACHE_FILE.read_bytes())) if CACHE_FILE.exists() else {}


def cached(key, fn):
    """Expensive results are computed once and stored in data/hier_cache.pkl (plain types)."""
    if key not in CACHE:
        CACHE[key] = fn()
        CACHE_FILE.write_bytes(pickle.dumps(to_plain(CACHE)))
    return CACHE[key]


G = pickle.loads((DATA / "hier_grids.pkl").read_bytes())
FACT, STARS = G["factors"], G["stars"]
N = len(STARS)
phys, truth = simulate_physics(STARS, rng)
beta = np.array([r["beta"] for r in STARS])
snr = np.array([r["snr"] for r in STARS])
print(f"{N} stars; truth psi = {np.round(truth.vec(), 4)}")


def gaia(sel=slice(None), anchors=True):
    M = phys["M_obs"][sel] if anchors else np.full(np.arange(N)[sel].size, np.nan)
    return dict(L_obs=phys["L_obs"][sel], T_obs=phys["T_obs"][sel], M_obs=M)


# ---------------------------------------------------------------- compressed likelihoods
t0 = time.time()
FULL = [grid_components(r, FACT) for r in STARS]
CK = {}
for K in (1, 2, 5, 10, 20, 50):
    CK[K] = [compress(c, K) for c in FULL]
print(f"components built ({time.time() - t0:.0f}s); full grid ~{np.mean([c['lw'].size for c in FULL]):.0f} cells/star")
captured = {}
for K, cs in CK.items():
    tot = np.array([np.logaddexp.reduce(c["lw"]) for c in FULL])
    kept = np.array([np.logaddexp.reduce(c["lw"]) for c in cs])
    captured[K] = np.exp(kept - tot)
    print(f"  K={K:3d}: median weight kept {np.median(captured[K]):.4f}, 5% {np.percentile(captured[K], 5):.4f}")


def kdata(K, sel=slice(None), anchors=True):
    lw, mu, S = pad([CK[K][i] for i in np.arange(N)[sel]])
    return dict(lw=lw, mu=mu, S=S, **gaia(sel, anchors))


DK = kdata(20)
DK_noanch = kdata(20, anchors=False)


# ---------------------------------------------------------------- fits
psi0s = [Hyperparameters(0.0, 0.3, np.zeros(2), np.array([0.1, 0.1]), 0.2),
         Hyperparameters(0.15, 0.1, np.array([-0.05, 0.03]), np.array([0.05, 0.05]), 0.02),
         Hyperparameters(-0.15, 0.2, np.array([0.1, -0.03]), np.array([0.03, 0.02]), 0.1)]
t0 = time.time()
hist_lb, psi_hat = cached("lbfgs", lambda: run_lbfgs(psi0s[0], DK)[:2])
print(f"L-BFGS (K=20): {len(hist_lb)} passes, {time.time() - t0:.1f}s, psi = {np.round(psi_hat.vec(), 4)}")
def _conv():
    out = {}
    for j, p0 in enumerate(psi0s):
        out[("L-BFGS", j)] = run_lbfgs(p0, DK)[0]
        out[("EM", j)] = run_em(p0, DK, n_iter=1500, tol=1e-12)
        out[("PX-EM", j)] = run_px_em(p0, DK, n_iter=1500, tol=1e-12)
        out[("SQUAREM", j)] = run_squarem(p0, DK, n_iter=500, tol=1e-12)
    return out


conv = cached("conv", _conv)
best = max(h[-1]["logL"] if np.isfinite(h[-1]["logL"]) else h[-2]["logL"] for h in conv.values())
print(f"convergence runs done ({time.time() - t0:.0f}s)")


def passes_to(h, gap):
    for e in h:
        if np.isfinite(e["logL"]) and best - e["logL"] < gap:
            return e["passes"]
    return np.nan


for meth in ("EM", "PX-EM", "SQUAREM", "L-BFGS"):
    p = [passes_to(conv[(meth, j)], 0.1) for j in range(3)]
    num[f"passes{meth.replace('-', '').replace('LBFGS', 'Lbfgs')}"] = (
        f"{np.nanmedian(p):.0f}" if np.isfinite(p).any() else r"$>1500$")
    print(f"  {meth}: passes to within 0.1 of the optimum: {p}")

# ---------------------------------------------------------------- h04 convergence figure
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
mcol = {"EM": COLORS[5], "PX-EM": COLORS[1], "SQUAREM": COLORS[2], "L-BFGS": COLORS[3]}
for (meth, j), h in conv.items():
    x = np.array([e["passes"] for e in h if np.isfinite(e["logL"])]) + 1
    gap = best - np.maximum.accumulate(np.array([e["logL"] for e in h if np.isfinite(e["logL"])]))
    ax[0].loglog(x, np.maximum(gap, 1e-3), color=mcol[meth], lw=1.2, alpha=0.85,
                 label=meth if j == 0 else None, ls=["-", "--", ":"][j])
    lls = np.array([e["logL"] if np.isfinite(e["logL"]) else -np.inf for e in h])
    keep = lls >= np.maximum.accumulate(lls)          # drop rejected line-search trials
    v = np.array([e["psi"].vec() for e in h])[keep]
    xs = (np.array([e["passes"] for e in h]) + 1)[keep]
    ax[1].semilogx(xs, v[:, 0], color=mcol[meth], lw=1.1, ls=["-", "--", ":"][j])
    ax[2].semilogx(xs, v[:, 1], color=mcol[meth], lw=1.1, ls=["-", "--", ":"][j])
ax[0].set_ylabel(r"$\log p(\psi^\star|D) - \log p(\psi|D)$")
ax[0].set_title("distance to the optimum")
ax[0].axhline(0.1, color="0.5", lw=0.8, ls=":")
ax[0].legend(fontsize=9)
for a, k, tl in ((ax[1], 0, r"$\mu_M$ (mean $\log M$)"), (ax[2], 1, r"$\sigma_M$")):
    a.axhline(truth.vec()[k], color="k", lw=1, ls="--", label="truth")
    a.axhline(psi_hat.vec()[k], color="0.5", lw=1, ls=":", label="optimum")
    a.set_title(tl)
ax[1].set_ylim(-0.2, 0.2)
ax[2].set_ylim(0, 0.35)
ax[1].legend(fontsize=9)
for a in ax:
    a.set_xlabel("passes over the data (E-steps)")
fig.tight_layout()
fig.savefig(FIGURES / "h04_convergence.pdf")
fig.savefig(FIGURES / "h04_convergence.png")
plt.close(fig)

# ---------------------------------------------------------------- full-grid refinement + per-star posteriors
def full_pass(psi, want=("map", "pit"), chunk=60):
    """One E-step pass over the full grids: MAP nu_max (marginal over Delta nu), MAP Delta nu, PIT.
    psi may be a list of hyperparameter draws, in which case the per-star posteriors are averaged
    (psi marginalised)."""
    psis = psi if isinstance(psi, list) else [psi]
    out = dict(nu=np.zeros(N), dnu=np.zeros(N), pit=np.zeros(N), pit_dnu=np.zeros(N), logZ=np.zeros(N))
    for sl in batch_slices(N, chunk):
        idx = np.arange(N)[sl]
        lw, mu, S = pad([FULL[i] for i in idx])
        g = gaia(sl)
        post = 0.0
        for q in psis:
            lz, _, pq = e_step(q, lw, mu, S, g["L_obs"], g["T_obs"], g["M_obs"], want_post=True)
            post = post + pq / len(psis)
        out["logZ"][sl] = lz
        for b, i in enumerate(idx):
            c = FULL[i]
            r = post[b, : c["lw"].size]
            fr = frequency_grid(STARS[i]["T"])
            prof = np.bincount(c["inu"], weights=r, minlength=fr.size)
            out["nu"][i] = fr[np.argmax(prof)]
            k = np.argmax(r)
            out["dnu"][i] = 10 ** c["mu"][k, 1]
            ly = phys["logy"][i]
            out["pit"][i] = r[c["mu"][:, 0] < ly[0]].sum()
            out["pit_dnu"][i] = r[c["mu"][:, 1] < ly[1]].sum()
    return out


t0 = time.time()
# refine on the full grid from the compressed optimum (a few passes) to measure compression bias
def full_value_grad(th):
    psi = from_theta(th)
    tot, st = 0.0, np.zeros(7)
    for sl in batch_slices(N, 60):
        idx = np.arange(N)[sl]
        lw, mu, S = pad([FULL[i] for i in idx])
        g = gaia(sl)
        lz, s_ = e_step(psi, lw, mu, S, g["L_obs"], g["T_obs"], g["M_obs"])
        tot += lz.sum()
        st += s_.sum(0)
    from gaia_asteroseismology.population_inference.gradient_optimization import (
        log_posterior_gradient,
    )
    return log_posterior(psi, tot), log_posterior_gradient(psi, st, N)


from scipy.optimize import minimize

from gaia_asteroseismology.population_inference.hierarchical_model import THETA_BOUNDS


def _refine():
    res = minimize(lambda th: tuple(-x for x in full_value_grad(th)), to_theta(psi_hat), jac=True,
                   method="L-BFGS-B", bounds=THETA_BOUNDS, options=dict(maxiter=60, gtol=1e-5))
    print(f"full-grid refinement: {res.nfev} passes, {time.time() - t0:.0f}s")
    return from_theta(res.x)


psi_full = cached("psi_full", _refine)
print(f"psi (full grid) = {np.round(psi_full.vec(), 4)}")

# ---------------------------------------------------------------- h05 MCMC corner
import corner
import emcee


def lp_theta(th, D):
    if np.any(np.abs(th) > 12) or th[1] < np.log(0.005) or np.any(th[4:6] < np.log(0.003)):
        return -np.inf
    psi = from_theta(th)
    return log_posterior(psi, log_marginal_likelihood(psi, D, chunk=N))


def _chains():
    chains = {}
    t0 = time.time()
    for lab, D, start in (("with anchors", DK, psi_hat), ("no anchors", DK_noanch, run_lbfgs(psi_hat, DK_noanch)[1])):
        nw = 28
        from gaia_asteroseismology.population_inference.hierarchical_model import BOUNDS_LO
        th0 = np.where(np.isfinite(BOUNDS_LO), np.maximum(to_theta(start), BOUNDS_LO + 0.1), to_theta(start))
        p0 = th0 + 1e-3 * rng.standard_normal((nw, 7))
        sampler = emcee.EnsembleSampler(nw, 7, lp_theta, args=(D,))
        sampler.run_mcmc(p0, 2000, progress=False)
        ch = sampler.get_chain(discard=600, thin=5, flat=True)
        chains[lab] = np.array([from_theta(c).vec() for c in ch])
        print(f"MCMC {lab}: {time.time() - t0:.0f}s, acc {np.mean(sampler.acceptance_fraction):.2f}")
    return chains


chains = cached("chains", _chains)
tv = truth.vec()
fig = corner.corner(chains["no anchors"], labels=HYPERPARAMETER_LABELS, color=COLORS[5], truths=tv, truth_color="k",
                    plot_datapoints=False, plot_density=False, levels=(0.39, 0.86), smooth=1.0,
                    label_kwargs=dict(fontsize=14), hist_kwargs=dict(density=True))
corner.corner(chains["with anchors"], fig=fig, color=COLORS[0], plot_datapoints=False, plot_density=False,
              levels=(0.39, 0.86), smooth=1.0, hist_kwargs=dict(density=True))
fig.legend(handles=[plt.Line2D([], [], color=COLORS[0], label=f"with anchors ({np.isfinite(phys['M_obs']).sum()} stars)"),
                    plt.Line2D([], [], color=COLORS[5], label="no anchors"),
                    plt.Line2D([], [], color="k", label="truth")], loc="upper right", fontsize=14)
fig.savefig(FIGURES / "h05_corner.pdf")
fig.savefig(FIGURES / "h05_corner.png", dpi=120)
plt.close(fig)
for lab, ch in chains.items():
    k = "A" if lab == "with anchors" else "NoA"
    for p, nm in enumerate(["muM", "sigM", "fnu", "fdnu", "snu", "sdnu", "eta"]):
        lo, md, hi = np.percentile(ch[:, p], [16, 50, 84])
        num[f"post{nm}{k}"] = f"{md:.3f}"
        num[f"err{nm}{k}"] = f"{(hi - lo) / 2:.3f}"
for p, nm in enumerate(["muM", "sigM", "fnu", "fdnu", "snu", "sdnu", "eta"]):
    num[f"true{nm}"] = f"{tv[p]:.3f}"
    num[f"hat{nm}"] = f"{psi_full.vec()[p]:.3f}"
num["nAnchors"] = f"{np.isfinite(phys['M_obs']).sum()}"


lucky = Hyperparameters(truth.mu_M + truth.f[0], 0.03, np.zeros(2), np.array([0.05, 0.05]), 1e-6)
ch = chains["with anchors"]
draws = [Hyperparameters.from_vec(v) for v in ch[rng.choice(len(ch), 16, replace=False)]]
methods = {"no prior": reference_hyperparameters("flat"), "naive prior": reference_hyperparameters("naive"),
           "naive prior, centred by luck": lucky, "hierarchical": psi_full,
           "hierarchical, $\\psi$ marginalised": draws, "oracle (true $\\psi$)": truth}
KEYS = ["Flat", "Naive", "Lucky", "Hier", "Marg", "Oracle"]
t0 = time.time()
POST = cached("POST", lambda: {k: full_pass(p) for k, p in methods.items()})
print(f"per-star posteriors ({time.time() - t0:.0f}s)")

numax_t = np.array([r["numax"] for r in STARS])
dnu_t = np.array([r["dnu"] for r in STARS])
Q_t = np.array([r["Q"] for r in STARS])
T_t = np.array([r["T"] for r in STARS])


def ok_nu(nu_hat):
    return numax_recovered(nu_hat, numax_t, dnu_t, T_t)


def ok_fine(nu_hat):
    modes = numax_t[:, None] + np.array([-1, 0, 1])[None, :] * dnu_t[:, None]
    d = np.abs(nu_hat[:, None] - modes)
    j = np.argmin(d, 1)
    tol = np.maximum(modes[np.arange(N), j] / (2 * Q_t), 2 / T_t)
    return ok_nu(nu_hat) & (d[np.arange(N), j] < tol)


def ok_dnu(dnu_hat):
    return np.abs(dnu_hat / dnu_t - 1) < 0.1


# ---------------------------------------------------------------- h06 recovery by region
regions = sorted(REG, key=lambda b: [0, 20, 45, 70, -85].index(b))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
w = 0.135
mc = dict(zip(methods, [COLORS[5], COLORS[2], COLORS[6], COLORS[0], COLORS[1], COLORS[3]]))
outl = phys["out"]
for a, (title, fn, key) in zip(ax, [(r"$\nu_{\max}$ within the mode envelope", ok_nu, "nu"),
                                    (r"$\nu_{\max}$ on a true mode", ok_fine, "nu"),
                                    (r"$\Delta\nu$ within 10\%", ok_dnu, "dnu")]):
    for k, (mname, P) in enumerate(POST.items()):
        s = fn(P[key])
        vals = [s[(beta == b) & (snr == 4.0)].mean() for b in regions]
        a.bar(np.arange(len(regions)) + (k - 2.5) * w, vals, w * 0.9, color=mc[mname],
              label=mname if a is ax[0] else None)
        a.plot(len(regions) + (k - 2.5) * w, s[outl].mean(), "o", color=mc[mname], ms=7)
        for b, v in zip(regions, vals):
            num[f"rec{['Nu', 'Fine', 'Dnu'][list(ax).index(a)]}{KEYS[k]}{REG[b][1]}"] = f"{100 * v:.0f}"
        num[f"rec{['Nu', 'Fine', 'Dnu'][list(ax).index(a)]}{KEYS[k]}Out"] = f"{100 * s[outl].mean():.0f}"
        num[f"rec{['Nu', 'Fine', 'Dnu'][list(ax).index(a)]}{KEYS[k]}All"] = f"{100 * s.mean():.0f}"
    a.set_xticks(range(len(regions) + 1), [REG[b][0].replace(" ", "\n") for b in regions] + ["Gaia\noutliers"],
                 fontsize=10)
    a.set_title(title)
    a.set_ylim(0, 1.05)
    a.minorticks_off()
ax[0].set_ylabel("fraction of stars (S/N = 4)")
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=10)
fig.savefig(FIGURES / "h06_recovery.pdf")
fig.savefig(FIGURES / "h06_recovery.png")
plt.close(fig)
num["nOutliers"] = f"{outl.sum()}"

# ---------------------------------------------------------------- h07 calibration
levels = np.linspace(0.05, 0.95, 19)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for a, key, title in ((ax[0], "pit", r"$\log\nu_{\max}$"), (ax[1], "pit_dnu", r"$\log\Delta\nu$")):
    for mname, P in POST.items():
        pit = P[key]
        cov = [np.mean((pit > (1 - c) / 2) & (pit < (1 + c) / 2)) for c in levels]
        a.plot(levels, cov, "o-", color=mc[mname], ms=4, label=mname)
        if key == "pit":
            num[f"cov{KEYS[list(POST).index(mname)]}"] = \
                f"{100 * np.mean((pit > 0.16) & (pit < 0.84)):.0f}"
    a.plot([0, 1], [0, 1], "k--", lw=1)
    a.set_xlabel("nominal coverage of the central interval")
    a.set_title(f"calibration of the posterior on {title}")
ax[0].set_ylabel("fraction of stars whose truth is inside")
ax[0].legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIGURES / "h07_calibration.pdf")
fig.savefig(FIGURES / "h07_calibration.png")
plt.close(fig)

# ---------------------------------------------------------------- h02 alias selection
def gaia_pred(psi, i):
    """Gaia-only predictive mean and sd of log nu_max for star i (good-measurement component)."""
    lam_m = 1 / psi.sig_M**2 + np.isfinite(phys["M_obs"][i]) / 0.04**2
    mu_m = (psi.mu_M / psi.sig_M**2 + np.nan_to_num(phys["M_obs"][i]) * np.isfinite(phys["M_obs"][i]) / 0.04**2) / lam_m
    mx = np.array([mu_m, phys["L_obs"][i], phys["T_obs"][i]])
    Px = np.array([1 / lam_m, SIG_L**2, 0.0085**2])
    m = A[0] @ mx + B0[0] + psi.f[0]
    sd = np.sqrt(A[0] ** 2 @ Px + psi.s[0] ** 2)
    return m, sd


sel = np.nonzero(((beta == 70.0) | (beta == -85.0) | (beta == 0.0)) & (snr == 4.0))[0]
fig, ax = plt.subplots(1, 2, figsize=(12, 5.4), sharex=True, sharey=True)
for a, (title, psi, P) in zip(ax, [("naive prior", methods["naive prior"], POST["naive prior"]),
                                   ("hierarchical prior (fitted)", psi_full, POST["hierarchical"])]):
    xs, ys, ss, cs = [], [], [], []
    for i in sel:
        c = CK[10][i]
        m, sd = gaia_pred(psi, i)
        wts = np.exp(c["lw"] - c["lw"].max())
        xs += [m] * len(wts)
        ys += list(c["mu"][:, 0])
        ss += list(40 * wts / wts.sum() + 2)
        cs += ["0.6"] * len(wts)
    a.scatter(xs, ys, s=ss, c="0.65", alpha=0.5, lw=0, label="likelihood modes (size = weight)")
    xm = np.array([gaia_pred(psi, i)[0] for i in sel])
    picked = np.log10(P["nu"][sel])
    good = ok_nu(P["nu"])[sel]
    a.scatter(xm[good], picked[good], s=14, c=COLORS[1], label="chosen, correct", zorder=3)
    a.scatter(xm[~good], picked[~good], s=22, c=COLORS[3], marker="x", label="chosen, wrong", zorder=3)
    sd_typ = np.median([gaia_pred(psi, i)[1] for i in sel])
    g = np.linspace(-3.0, -0.3, 10)
    a.plot(g, g, "k-", lw=1)
    a.fill_between(g, g - 2 * sd_typ, g + 2 * sd_typ, color=COLORS[0], alpha=0.12, lw=0,
                   label=r"prior $\pm2\sigma$")
    a.set_title(f"{title}: {100 * good.mean():.0f}\\% correct")
    a.set_xlabel(r"Gaia-predicted $\log_{10}\nu_{\max}$ [d$^{-1}$] (from $L$, $T_{\rm eff}$, $\psi$)")
ax[0].set_ylabel(r"$\log_{10}\nu$ of likelihood modes [d$^{-1}$]")
ax[0].legend(fontsize=8, loc="upper left")
ax[0].set_xlim(-3.0, -0.4)
ax[0].set_ylim(-3.1, -0.3)
fig.tight_layout()
fig.savefig(FIGURES / "h02_alias_selection.pdf")
fig.savefig(FIGURES / "h02_alias_selection.png")
plt.close(fig)

# ---------------------------------------------------------------- h03 per-star fits
okn = ok_nu(POST["naive prior"]["nu"])
nu_h_all = POST["hierarchical"]["nu"]
central = np.abs(nu_h_all - numax_t) < np.maximum(numax_t / (2 * Q_t), 2 / T_t)   # on the nu_max mode itself
picks = []
for b in (0.0, 70.0, -85.0):
    cand = np.nonzero((beta == b) & (snr == 4.0) & ~outl & ~okn & central)[0]
    picks.append(cand[0] if cand.size else np.nonzero((beta == b) & (snr == 4.0) & central)[0][0])
cand = np.nonzero(outl & ~okn & central & (snr >= 4.0))[0]
picks.append(cand[0] if cand.size else np.nonzero(outl & central)[0][0])
fig, ax = plt.subplots(2, 4, figsize=(17, 7.2), gridspec_kw=dict(height_ratios=[1, 1.1]))
for j, i in enumerate(picks):
    r = STARS[i]
    c = FULL[i]
    fr = frequency_grid(r["T"])
    t, y, sig = r["t"], r["y"], r["sig"]
    nu_h = POST["hierarchical"]["nu"][i]
    jn = np.argmin(np.abs(fr - nu_h))
    kc = np.argmax(r["L2"][jn])
    Q = QS[r["iq"][jn, kc]]
    s2 = np.full(t.size, sig**2)
    v = max(np.var(y) - sig**2, 0.25 * sig**2)
    a_amp = np.sqrt(v / (1 + 2 * 0.7**2 + 0.5**2))
    gp = celerite2.GaussianProcess(solar_like_kernel(nu_h, a_amp, Q, dnu_factor=FACT[kc]))
    o = np.argsort(t)
    gp.compute(t[o], diag=s2)
    td = np.linspace(t.min() - 20, t.max() + 20, 3000)
    mpred, vpred = gp.predict(y[o] - y.mean(), t=td, return_var=True)
    a = ax[0, j]
    a.fill_between(td, mpred - np.sqrt(vpred) + y.mean(), mpred + np.sqrt(vpred) + y.mean(), color=COLORS[0],
                   alpha=0.25, lw=0)
    a.plot(td, mpred + y.mean(), color=COLORS[0], lw=0.8, label="GP prediction at the posterior $\\nu_{\\max}$")
    a.errorbar(t, y, sig, fmt="o", ms=3, color="k", lw=0.6, label="DR4 epochs")
    a.set_title(f"{REG[r['beta']][0]}" + (" (Gaia outlier)" if outl[i] else "")
                + f", $1/\\nu_{{\\max}}={1 / r['numax']:.0f}$\\,d", fontsize=11)
    a.set_xlabel("TCB $-$ 2010 [d]")
    if j == 0:
        a.set_ylabel("flux (units of mode rms)")
        a.legend(fontsize=8, loc="upper left")
    # bottom: likelihood profile, priors, posterior in nu
    b_ = ax[1, j]
    prof = np.full(fr.size, -np.inf)
    np.logaddexp.at(prof, c["inu"], c["lw"])
    lnu = np.log10(fr)
    for (lab, psi, col, ls) in (("naive prior", methods["naive prior"], COLORS[2], "--"),
                                ("hierarchical prior", psi_full, COLORS[0], "-")):
        m, sd = gaia_pred(psi, i)
        pr = (1 - psi.eta) * np.exp(-0.5 * ((lnu - m) / sd) ** 2) / sd
        sdo = np.sqrt(sd**2 + SIG_OUT**2)
        pr = pr + psi.eta * np.exp(-0.5 * ((lnu - m) / sdo) ** 2) / sdo
        b_.plot(per_day_to_microhertz(fr), pr / pr.max(), color=col, ls=ls, lw=1.4, label=lab)
    b_.plot(per_day_to_microhertz(fr), np.exp(prof - prof.max()), color="0.55", lw=0.8, label="likelihood")
    for jm in (-1, 1):
        b_.axvline(per_day_to_microhertz(r["numax"] + jm * r["dnu"]), color="k", lw=0.6, ls=":")
    b_.axvline(per_day_to_microhertz(r["numax"]), color="k", lw=1.2, ls=":", label=r"true modes ($\nu_{\max}$ thick)")
    nu_n = POST["naive prior"]["nu"][i]
    b_.axvline(per_day_to_microhertz(nu_n), color=COLORS[2], lw=1.2, ls="-.", label="naive posterior max")
    b_.axvline(per_day_to_microhertz(nu_h), color=COLORS[3], lw=1.5, label="hierarchical posterior max")
    b_.set_xscale("log")
    b_.set_xlim(0.02, 4.6)
    b_.set_ylim(0, 1.1)
    b_.set_xlabel(r"$\nu$ [$\mu$Hz]")
    if j == 0:
        b_.set_ylabel("relative density")
        b_.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(FIGURES / "h03_star_fits.pdf")
fig.savefig(FIGURES / "h03_star_fits.png")
plt.close(fig)

# ---------------------------------------------------------------- h08 scaling
fig, ax = plt.subplots(1, 4, figsize=(18, 4.3))
# (a) hyperparameter precision vs subsample size (Fisher from the observed information)
sizes = [200, 400, 800, 1600, 3600]
errs = []
for n_ in sizes:
    idx = rng.choice(N, n_, replace=False) if n_ < N else np.arange(N)
    D = {k: v[idx] for k, v in DK.items()}
    _, ps, _ = run_lbfgs(psi_hat, D)
    th = to_theta(ps)
    H = np.zeros((7, 7))
    e = 1e-4
    for k in range(7):
        gp_ = value_and_grad(th + e * np.eye(7)[k], D)[1]
        gm_ = value_and_grad(th - e * np.eye(7)[k], D)[1]
        H[k] = (gp_ - gm_) / (2 * e)
    cov = np.linalg.inv(-0.5 * (H + H.T))
    sd_theta = np.sqrt(np.diag(cov))
    v = ps.vec()
    # back to natural units (delta method)
    jac = np.array([1, v[1], 1, 1, v[4], v[5], v[6] * (1 - v[6])])
    errs.append(sd_theta * jac)
errs = np.array(errs)
for p, (nm, c) in enumerate(zip(HYPERPARAMETER_LABELS, COLORS)):
    if p in (0, 1, 2, 3, 6):
        ax[0].loglog(sizes, errs[:, p], "o-", color=c, label=nm)
        ax[0].loglog([sizes[-1], 1e9], errs[-1, p] * np.sqrt(sizes[-1] / np.array([sizes[-1], 1e9])), ":", color=c)
ax[0].set_xlabel("stars used to fit $\\psi$")
ax[0].set_ylabel("1$\\sigma$ uncertainty")
ax[0].set_title("(a) precision vs sample size")
ax[0].legend(fontsize=8, ncol=2)
ax[0].axhline(0.005, color="0.5", ls="--", lw=0.8)
num["errMuMfull"] = f"{errs[-1, 0]:.3f}"
num["nForTenMilli"] = f"{(errs[-1, 0] / 0.001) ** 2 * sizes[-1]:.1e}"
# (b) compression
Ks = sorted(CK)
dpsi, keepw = [], []
for K in Ks:
    _, ps, _ = run_lbfgs(psi_hat, kdata(K))
    dpsi.append(np.abs(ps.vec() - psi_full.vec()))
    keepw.append(np.median(captured[K]))
dpsi = np.array(dpsi)
for p, c in zip((0, 1, 2, 6), (COLORS[0], COLORS[1], COLORS[2], COLORS[6])):
    ax[1].semilogy(Ks, np.maximum(dpsi[:, p], 1e-5), "o-", color=c, label=HYPERPARAMETER_LABELS[p])
ax[1].set_xscale("log")
ax[1].set_xlabel("modes kept per star $K$")
ax[1].set_ylabel(r"$|\psi_K - \psi_{\rm full\ grid}|$")
ax[1].set_title("(b) compression bias")
ax2 = ax[1].twinx()
ax2.plot(Ks, keepw, "k--", lw=1)
ax2.set_ylabel("median likelihood weight kept", fontsize=10)
ax2.set_ylim(0, 1.05)
ax[1].legend(fontsize=8, loc="center right")
KW = {1: "One", 2: "Two", 5: "Five", 10: "Ten", 20: "Twenty", 50: "Fifty"}
for K, d_ in zip(Ks, dpsi):
    num[f"compK{KW[K]}"] = f"{d_[0]:.4f}"
    num[f"keep{KW[K]}"] = f"{100 * np.median(captured[K]):.1f}"
# (c) online EM vs full batch
for B_, c in ((50, COLORS[2]), (200, COLORS[1]), (800, COLORS[0])):
    tr = run_online_em(psi0s[0], DK, B_, 40 * N, rng=1)
    x = np.array([s for s, _ in tr]) / N
    ax[2].loglog(x, [abs(p.mu_M + p.f[0] - (psi_hat.mu_M + psi_hat.f[0])) + 1e-6 for _, p in tr], color=c,
                 lw=1, label=f"online EM, batch {B_}")
h = conv[("L-BFGS", 0)]
ax[2].loglog(np.array([e["passes"] for e in h]) + 1,
             [abs(e["psi"].mu_M + e["psi"].f[0] - (psi_hat.mu_M + psi_hat.f[0])) + 1e-6 for e in h],
             color=COLORS[3], lw=1.5, label="full-batch L-BFGS")
h = conv[("EM", 0)]
ax[2].loglog(np.array([e["passes"] for e in h]) + 1,
             [abs(e["psi"].mu_M + e["psi"].f[0] - (psi_hat.mu_M + psi_hat.f[0])) + 1e-6 for e in h],
             color=COLORS[5], lw=1.5, label="full-batch EM")
ax[2].set_xlabel("passes over the data")
ax[2].set_ylabel(r"$|(\mu_M+f_\nu) - {\rm optimum}|$")
ax[2].set_title(r"(c) the well-measured combination")
ax[2].legend(fontsize=8)
# (d) cost per pass
tpass = []
for n_ in (500, 1000, 2000, 3600):
    D = {k: v[:n_] for k, v in DK.items()}
    t0 = time.time()
    for _ in range(3):
        value_and_grad(to_theta(psi_hat), D, chunk=n_)
    tpass.append((time.time() - t0) / 3)
per_star = tpass[-1] / 3600
ns = np.array([1e6, 1e7, 1e8, 1e9])
ax[3].loglog([500, 1000, 2000, 3600], tpass, "ko", label="measured (1 core, numpy, $K=20$)")
ax[3].loglog(ns, ns * per_star, "k-", label="one pass, 1 core")
ax[3].loglog(ns, ns * per_star * 150 / 1000, "--", color=COLORS[3], label="150 passes on 1000 cores")
ax[3].axhline(3600, color="0.5", lw=0.8, ls=":")
ax[3].text(2e3, 4500, "1 hour", fontsize=9, color="0.4")
ax[3].set_xlabel("number of stars")
ax[3].set_ylabel("wall time [s]")
ax[3].set_title("(d) cost of fitting $\\psi$")
ax[3].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "h08_scaling.pdf")
fig.savefig(FIGURES / "h08_scaling.png")
plt.close(fig)
num.update(usPerStarPass=f"{1e6 * per_star:.0f}", hPassBillion=f"{1e9 * per_star / 3600:.0f}",
           hFitBillionThousand=f"{1e9 * per_star * 150 / 1000 / 3600:.1f}",
           bytesPerStar=f"{20 * 6 * 4}", tbBillion=f"{1e9 * 20 * 6 * 4 / 1e12:.1f}",
           nHier=f"{N}", fullCells=f"{np.mean([c['lw'].size for c in FULL]):.0f}")
save_numbers(num)
(DATA / "hier_results.pkl").write_bytes(pickle.dumps(to_plain(
    dict(psi_hat=psi_hat, psi_full=psi_full, truth=truth, chains=chains, errs=errs, sizes=sizes))))
print("done")
