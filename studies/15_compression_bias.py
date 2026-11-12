"""
Step 15: how much does compressing each star's likelihood bias the population fit? (M5c, design D12)

A toy population where every evidence is known exactly, so that each compression of the per-star
likelihood can be compared with the exact answer on the same stars. One parameter per star, θ (think
ln νmax), drawn from the population N(μ, τ²); the hyperparameters Λ = (μ, τ) are fitted by maximising

    log L(Λ) = Σ_i log Z_i(Λ),        Z_i(Λ) = ∫ L_i(θ) N(θ; μ, τ²) dθ .

Each star's likelihood is one peak, or a peak and an alias (offset δ, weight a), of width s_i:

    L_i(θ) = (1 − a_i) N(θ; x_i, s_i²) + a_i N(θ; x_i − δ_i, s_i²),

with s_i log-uniform from 0.003 (narrower than any grid cell) to 3 (uninformative), half the stars with an
alias. Z_i(Λ) is then a sum of Gaussians (exact). The compressions:

  grid h      Z ≈ Σ_c L(θ_c) N(θ_c; μ, τ²) h on cells of width h over [−5, 5] (h = 0.05, 0.01, 0.005)
  points M    M draws from the star's posterior under a broad interim prior p₀ = N(0, 1), reweighted:
              Z(Λ) ≈ Z₀ (1/M) Σ_j N(θ_j; μ, τ²) / p₀(θ_j)                       (M = 100, 300, 1000)
  + var/2     the same, with the first-order correction of log Z: + Var(r)/(2 M r̄²), r = N/p₀
  Gaussian    the posterior's mean and variance (from 1000 points) as one Gaussian; Z(Λ) by the
              Gaussian-ratio integral (analytic)
  per peak    one Gaussian per peak of the scan (points assigned to the nearest peak; peaks closer than
              4 posterior widths merged), the same integral

Per star: the error of log Z_i at the true Λ (what class probabilities see), and the mean error as Λ moves
(its slope is what biases Λ). Population: Λ̂(method) − Λ̂(exact) on the same stars (paired, so the
sampling of stars cancels). Its mean over realisations is the systematic bias b, which does not shrink with
N, so b/σ(N) grows as √N; its scatter is Monte Carlo noise, which shrinks like σ(N) ∝ N^(−1/2) and only
widens the error bars. Truth Λ = (0.3, 0.28); N = 20000 stars, 10 realisations.

Cache: data/compression_bias.pkl (--rerun; --quick for a small run). Figures c01 (per star), c02
(population); numbers \\cb... in notes/numbers.tex; write-up in the lab notebook (notes/lab_notebook), Chapter A13.
"""
import pickle
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from study_support import DATA, FIGURES, apply_style, replace_numbers

CACHE = DATA / "compression_bias.pkl"
TRUTH = (0.3, 0.28)
N_STARS, N_REAL, SEED = 20000, 10, 1500
S_RANGE = (0.003, 3.0)
ALIAS_FRACTION, ALIAS_OFFSET = 0.5, 0.3
GRID_STEPS = (0.2, 0.1, 0.05, 0.02, 0.01, 0.005)
POINTS = (30, 100, 300, 1000, 3000)
LOG_2PI = np.log(2 * np.pi)
METHODS = ([f"grid {h:g}" for h in GRID_STEPS] + [f"points {m}" for m in POINTS]
           + [f"points {m} + var/2" for m in POINTS] + ["Gaussian", "per peak"])


def stored(k):
    """Numbers stored per star by a compression, in this 1-D toy (besides log Z₀)."""
    if k.startswith("grid"):
        return int(round(10 / float(k.split()[1]))) + 1         # log L per cell over [−5, 5]
    if k.startswith("points"):
        return int(k.split()[1])                                # θ per point (p₀ is known)
    return 2 if k == "Gaussian" else 6                          # mean, variance (per peak: ×2, + weight)


def log_normal(x, m, sd):
    return -0.5 * ((x - m) / sd) ** 2 - np.log(sd) - 0.5 * LOG_2PI


# ---------------------------------------------------------------- the stars
def draw_stars(rng, n):
    """θ from the population; a likelihood of one or two peaks per star (module docstring)."""
    mu, tau = TRUTH
    theta = mu + tau * rng.standard_normal(n)
    s = np.exp(rng.uniform(*np.log(S_RANGE), n))
    alias = rng.random(n) < ALIAS_FRACTION
    a = np.where(alias, rng.uniform(0.1, 0.9, n), 0.0)
    d = np.where(alias, ALIAS_OFFSET * rng.choice([-1.0, 1.0], n), 0.0)
    from_alias = rng.random(n) < a
    x = theta + np.where(from_alias, d, 0.0) + s * rng.standard_normal(n)
    centres = np.stack([x, x - d], axis=1)                     # the peaks of L_i(θ)
    log_w = np.log(np.stack([1 - a, np.maximum(a, 1e-300)], axis=1))
    return dict(centres=centres, log_w=log_w, s=s, alias=alias)


def exact_log_z(st, mu, tau):
    sd = np.sqrt(st["s"] ** 2 + tau**2)[:, None]
    return logsumexp(st["log_w"] + log_normal(st["centres"], mu, sd), axis=1)


def posterior_components(st):
    """The posterior under p₀ = N(0, 1): weights, means, variances of its two Gaussians; log Z₀."""
    s2 = st["s"][:, None] ** 2
    v = np.broadcast_to(1.0 / (1.0 / s2 + 1.0), st["centres"].shape)
    m = v * st["centres"] / s2
    lw = st["log_w"] + log_normal(st["centres"], 0.0, np.sqrt(s2 + 1.0))
    log_z0 = logsumexp(lw, axis=1)
    return lw - log_z0[:, None], m, v, log_z0


def draw_points(st, rng, m_max):
    lw, m, v, log_z0 = posterior_components(st)
    k = (rng.random((st["s"].size, m_max)) < np.exp(lw[:, 1:2])).astype(int)
    pts = np.take_along_axis(m, k, 1) + np.sqrt(np.take_along_axis(v, k, 1)) * rng.standard_normal(k.shape)
    return pts, log_z0, m


def log_gauss_ratio(m, v, mu, tau):
    """log ∫ N(θ; m, v) N(θ; μ, τ²) / N(θ; 0, 1) dθ (analytic; v < 1 so it converges)."""
    a = 1 / v + 1 / tau**2 - 1
    b = m / v + mu / tau**2
    c = m**2 / v + mu**2 / tau**2
    return (-0.5 * np.log(2 * np.pi * v) - 0.5 * np.log(2 * np.pi * tau**2) + 0.5 * LOG_2PI
            + 0.5 * np.log(2 * np.pi / a) + b**2 / (2 * a) - c / 2)


# ---------------------------------------------------------------- the compressions
def make_estimators(st, rng):
    """log Z_i(μ, τ) for every method, as closures over the stored compression."""
    pts, log_z0, peak_means = draw_points(st, rng, max(POINTS))
    lp0 = log_normal(pts, 0.0, 1.0)
    est = {"exact": lambda mu, tau: exact_log_z(st, mu, tau)}

    def points(m, correct):
        p, l0 = pts[:, :m], lp0[:, :m]

        def f(mu, tau):
            lr = log_normal(p, mu, tau) - l0
            lz = logsumexp(lr, axis=1) - np.log(m)
            if correct:
                r = np.exp(lr - lr.max(axis=1, keepdims=True))
                lz = lz + 0.5 * r.var(axis=1) / r.mean(axis=1) ** 2 / m
            return log_z0 + lz
        return f

    for m in POINTS:
        est[f"points {m}"] = points(m, False)
        est[f"points {m} + var/2"] = points(m, True)

    g_m, g_v = pts.mean(axis=1), pts.var(axis=1)
    est["Gaussian"] = lambda mu, tau: log_z0 + log_gauss_ratio(g_m, g_v, mu, tau)

    # peaks closer than 4 posterior widths are one peak (a split would truncate both halves)
    apart = np.abs(peak_means[:, 1] - peak_means[:, 0]) > 4 * np.sqrt(posterior_components(st)[2][:, 0])
    nearest = np.where(apart[:, None], np.argmin(np.abs(pts[:, :, None] - peak_means[:, None, :]), axis=2), 0)
    comps = []
    for k in (0, 1):
        sel = nearest == k
        cnt = sel.sum(axis=1)
        mean = np.where(cnt > 0, (pts * sel).sum(axis=1) / np.maximum(cnt, 1), 0.0)
        var = np.where(cnt > 1, ((pts - mean[:, None]) ** 2 * sel).sum(axis=1) / np.maximum(cnt - 1, 1), 1e-12)
        comps.append((np.log(np.maximum(cnt, 1e-300) / pts.shape[1]), mean, np.clip(var, 1e-12, 0.999)))
    est["per peak"] = lambda mu, tau: log_z0 + logsumexp(
        np.stack([lw + log_gauss_ratio(mn, vr, mu, tau) for lw, mn, vr in comps], axis=1), axis=1)

    for h in GRID_STEPS:
        cells = np.arange(-5.0, 5.0 + h / 2, h)
        log_l = np.empty((st["s"].size, cells.size), np.float32)
        for i0 in range(0, st["s"].size, 2000):
            sl = slice(i0, i0 + 2000)
            log_l[sl] = logsumexp(st["log_w"][sl, :, None] + log_normal(
                cells[None, None, :], st["centres"][sl, :, None], st["s"][sl, None, None]), axis=1)

        def grid(mu, tau, log_l=log_l, cells=cells, h=h):
            return logsumexp(log_l + (log_normal(cells, mu, tau) + np.log(h))[None, :], axis=1)
        est[f"grid {h:g}"] = grid
    return est


# ---------------------------------------------------------------- the population fit
def fit(f):
    res = minimize(lambda p: -np.sum(f(p[0], np.exp(p[1]))), [TRUTH[0], np.log(TRUTH[1])],
                   method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-7, maxiter=2000))
    return np.array([res.x[0], np.exp(res.x[1])])


def sigma_stat(f, lam):
    """Statistical errors of (μ, τ) from the curvature of −log L at its maximum."""
    h = np.array([1e-3, 1e-3])

    def nll(p):
        return -np.sum(f(p[0], p[1]))
    H = np.empty((2, 2))
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * h[i], np.eye(2)[j] * h[j]
            H[i, j] = (nll(lam + ei + ej) - nll(lam + ei - ej) - nll(lam - ei + ej) + nll(lam - ei - ej)) \
                / (4 * h[i] * h[j])
    return np.sqrt(np.diag(np.linalg.inv(H)))


def realisation(args):
    """One set of stars: the fits of every compression (paired with the exact fit); for the first set,
    the per-star errors and the reweighting efficiency of the points at the truth."""
    r, n_stars = args
    t0 = time.time()
    rng = np.random.default_rng(SEED + r)
    st = draw_stars(rng, n_stars)
    est = make_estimators(st, rng)
    lam_exact = fit(est["exact"])
    out = dict(sigma=sigma_stat(est["exact"], lam_exact),
               fit={k: fit(f) - lam_exact for k, f in est.items() if k != "exact"}, per_star=None)
    if r == 0:
        ex = est["exact"](*TRUTH)
        mus = TRUTH[0] + np.linspace(-0.15, 0.15, 13)
        taus = TRUTH[1] * np.exp(np.linspace(-0.4, 0.4, 13))
        pts, _, _ = draw_points(st, np.random.default_rng(SEED - 1), 1000)
        lr = log_normal(pts, *TRUTH) - log_normal(pts, 0.0, 1.0)
        w = np.exp(lr - lr.max(axis=1, keepdims=True))
        out["per_star"] = dict(
            s=st["s"], alias=st["alias"], mus=mus, taus=taus,
            efficiency=w.sum(axis=1) ** 2 / (w.shape[1] * (w**2).sum(axis=1)),
            err={k: est[k](*TRUTH) - ex for k in METHODS},
            slope_mu={k: np.array([np.mean(est[k](m, TRUTH[1]) - est["exact"](m, TRUTH[1]))
                                   for m in mus]) for k in METHODS},
            slope_tau={k: np.array([np.mean(est[k](TRUTH[0], t) - est["exact"](TRUTH[0], t))
                                    for t in taus]) for k in METHODS})
    print(f"realisation {r}: {time.time() - t0:.0f} s", flush=True)
    return out


def run(n_stars, n_real):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(min(n_real, 5)) as pool:
        res = pool.map(realisation, [(r, n_stars) for r in range(n_real)], chunksize=1)
    return dict(n_stars=n_stars, fits=[r["fit"] for r in res], sigma=[r["sigma"] for r in res],
                per_star=res[0]["per_star"])


# ---------------------------------------------------------------- figures
# six compressions in the per-star figure: a fixed colour each (validated categorical order), a line
# style per family (grids dashed, points solid, summary dotted) so identity is never colour alone
SHOWN = ["grid 0.05", "grid 0.01", "points 100", "points 1000", "points 1000 + var/2", "per peak"]
COLOUR = dict(zip(SHOWN, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
FAMILY = {"grid": ("--", "s"), "points": ("-", "o"), "per peak": (":", "D")}
LABEL = {**{f"grid {h:g}": f"grid, step {h:g}" for h in GRID_STEPS},
         **{f"points {m}": f"{m} points" for m in POINTS},
         **{f"points {m} + var/2": f"{m} points, corrected" for m in POINTS},
         "Gaussian": "one Gaussian", "per peak": "Gaussian per peak"}
_WORDS = {30: 'Thirty', 100: 'Hundred', 300: 'ThreeHundred', 1000: 'Thousand', 3000: 'ThreeThousand'}
_GRIDS = {0.2: 'GridFifth', 0.1: 'GridTenth', 0.05: 'GridCoarse', 0.02: 'GridFiftieth', 0.01: 'GridMid', 0.005: 'GridFine'}
MACRO = {**{f"grid {h:g}": name for h, name in _GRIDS.items()},
         **{f"points {m}": f"Points{_WORDS[m]}" for m in POINTS},
         **{f"points {m} + var/2": f"Points{_WORDS[m]}Corr" for m in POINTS},
         "Gaussian": "Gauss", "per peak": "PerPeak"}
INK, MUTED = "#0b0b0b", "#52514e"
STATUS = dict(good="#0ca30c", warning="#fab219", critical="#d03b3b")


def line_style(k):
    ls, mk = FAMILY["grid" if k.startswith("grid") else "points" if k.startswith("points") else "per peak"]
    return dict(color=COLOUR[k], ls=ls, marker=mk, lw=2.4, ms=7)


def style():
    apply_style()
    plt.rcParams.update({"font.size": 17, "axes.labelsize": 18, "axes.titlesize": 18,
                         "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 15,
                         "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.labelcolor": INK, "text.color": INK})


def figure_per_star(d):
    style()
    ps = d["per_star"]
    fig = plt.figure(figsize=(12.5, 11))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.42, wspace=0.3)
    axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
    ax = axes[0]
    bins = np.exp(np.linspace(*np.log(S_RANGE), 11))
    mid = np.sqrt(bins[1:] * bins[:-1])
    for k in SHOWN:
        e = np.abs(ps["err"][k])
        med = [np.median(e[(ps["s"] >= lo) & (ps["s"] < hi)]) for lo, hi in zip(bins[:-1], bins[1:])]
        ax.plot(mid, np.maximum(med, 1e-5), label=LABEL[k], **line_style(k))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 100)
    ax.set_xlabel("width of the star's likelihood")
    ax.set_ylabel(r"error in $\log Z$ [nats]")
    ax.text(0.02, 0.93, "← bright stars", transform=ax.transAxes, fontsize=15, color=MUTED, va="top")
    ax.text(0.98, 0.93, "no signal →", transform=ax.transAxes, fontsize=15, color=MUTED, va="top", ha="right")
    ax.set_title("(a) one star's error")
    for ax, key, x, xl, title, ylim in ((axes[1], "slope_mu", ps["mus"] - TRUTH[0], r"shift of the centre $\mu$",
                                         r"(b) as the centre moves", (-0.12, 0.06)),
                                        (axes[2], "slope_tau", np.log(ps["taus"] / TRUTH[1]),
                                         r"shift of the width, $\ln\tau$", r"(c) as the width moves", (-0.8, 0.6))):
        for k in SHOWN:
            y = (ps[key][k] - ps[key][k][len(x) // 2]) * 1e3
            ax.plot(x, y, markevery=3, **line_style(k))
            if np.max(np.abs(y)) > ylim[1] - ylim[0]:          # off scale: say so where it leaves
                ax.text(0.03, 0.04, f"{LABEL[k]}: off scale\n(up to {np.max(np.abs(y)):.0f})",
                        transform=ax.transAxes, fontsize=13, color=MUTED)
        ax.set_ylim(*ylim)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xlabel(xl)
        ax.set_ylabel(r"average error [$10^{-3}$ nats]")
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005),
               handlelength=2.6, columnspacing=1.6)
    fig.subplots_adjust(bottom=0.15, top=0.95, left=0.1, right=0.97)
    fig.savefig(FIGURES / "c01_compression_per_star.pdf")
    plt.close(fig)


def population_numbers(d):
    """Per method: the systematic bias of (μ, τ) (mean over realisations), its error, and the Monte
    Carlo scatter in units of σ (constant in N); σ at the study's N."""
    sig = np.mean(d["sigma"], axis=0)
    out = {}
    for k in METHODS:
        b = np.array([f[k] for f in d["fits"]])
        sd = b.std(axis=0, ddof=1) if len(b) > 1 else 0 * b[0]
        out[k] = (b.mean(axis=0), sd / np.sqrt(len(b)), sd / sig)
    return sig, out


RANKED = ["grid 0.05", "grid 0.01", "grid 0.005", "points 100", "points 300", "points 1000", "points 3000",
          "points 100 + var/2", "points 1000 + var/2", "points 3000 + var/2", "Gaussian", "per peak"]


def worst_bias(d, k, n_target=1e8):
    """The worse of (μ, τ) in σ at n_target stars: (value, is it a detection or an upper limit)."""
    sig, bias = population_numbers(d)
    b, e, _ = bias[k]
    scale = sig * np.sqrt(d["n_stars"] / n_target)
    det = np.abs(b) > 2 * e
    v = np.where(det, np.abs(b), np.abs(b) + 2 * e) / scale
    j = int(np.argmax(v))
    return float(v[j]), bool(det[j])


def figure_pareto(d, n_target=1e8):
    """Storage per star against the population bias at n_target stars, one curve per family."""
    style()
    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    lo, hi = 3e-3, 2000
    for (a, b), c, txt in (((lo, 1), STATUS["good"], "negligible"), ((1, 3), STATUS["warning"], "marginal"),
                           ((3, hi), STATUS["critical"], "biased")):
        ax.axhspan(a, b, color=c, alpha=0.12, lw=0)
        ax.text(1.25, b / 1.6, txt, va="top", fontsize=15, color=MUTED)
    ax.axhline(1, color=MUTED, lw=1)
    fams = [("grids", [f"grid {h:g}" for h in GRID_STEPS], "#2a78d6", "s", "--",
             [f"{h:g}" for h in GRID_STEPS]),
            ("points", [f"points {m}" for m in POINTS], "#eb6834", "o", "-", [str(m) for m in POINTS]),
            ("points, corrected", [f"points {m} + var/2" for m in POINTS], "#1baf7a", "^", "-",
             [str(m) for m in POINTS]),
            ("Gaussian summaries", ["Gaussian", "per peak"], "#6250d6", "D", ":", ["one", "per peak"])]
    for name, keys, c, mk, ls, tags in fams:
        xs = np.array([stored(k) for k in keys])
        vals = [worst_bias(d, k, n_target) for k in keys]
        ys = np.array([max(v, lo * 1.3) for v, _ in vals])
        ax.plot(xs, ys, ls=ls, color=c, lw=2.2, label=name, zorder=2)
        for x, y, (v, det), tag in zip(xs, ys, vals, tags):
            if det:
                ax.plot(x, y, mk, ms=11, color=c, mec="white", mew=1.5, zorder=3)
            else:
                ax.plot(x, y, mk, ms=11, mfc="white", mec=c, mew=2, zorder=3)
                ax.annotate("", xy=(x, y / 2.3), xytext=(x, y / 1.15),
                            arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6), zorder=2)
            ax.annotate(tag, (x, y), textcoords="offset points", xytext=(8, 6), fontsize=12, color=MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.set_xlim(1, 6e3)
    ax.set_xlabel("numbers stored per star (this 1-D toy)")
    ax.set_ylabel(r"bias at $10^8$ stars [statistical errors]")
    ax.plot([], [], "o", ms=11, mfc="white", mec=MUTED, mew=2, label="upper limit (none detected)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=14, bbox_to_anchor=(0.0, 0.0))
    ax.set_title("storage against bias: lower left is better")
    fig.tight_layout()
    fig.savefig(FIGURES / "c03_compression_pareto.pdf")
    plt.close(fig)


def figure_population(d, n_target=1e8):
    """A ranked dot chart: bias / σ at n_target stars for each compression, the worse of μ and τ first."""
    style()
    sig, bias = population_numbers(d)
    scale = sig * np.sqrt(d["n_stars"] / n_target)
    rows = []
    for k in RANKED:
        b, e, _ = bias[k]
        val = np.abs(b) / scale
        lim = (np.abs(b) + 2 * e) / scale
        sigf = np.abs(b) > 2 * e
        rows.append((k, val, lim, sigf, np.max(np.where(sigf, val, lim))))
    rows.sort(key=lambda r: r[4])
    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    lo, hi = 3e-3, 300
    for (a, b), c, txt in (((lo, 1), STATUS["good"], "negligible"), ((1, 3), STATUS["warning"], "marginal"),
                           ((3, hi), STATUS["critical"], "biased")):
        ax.axvspan(a, b, color=c, alpha=0.12, lw=0)
        ax.text(np.sqrt(a * b), len(rows) - 0.35, txt, ha="center", fontsize=15, color=MUTED)
    ax.axvline(1, color=MUTED, lw=1)
    for y, (k, val, lim, sigf, _) in enumerate(rows):
        ax.axhline(y, color="#e5e4e0", lw=0.8, zorder=0)
        for j, (mk, colr, off) in enumerate((("o", "#2a78d6", 0.13), ("s", "#eb6834", -0.13))):
            yy = y + off
            if sigf[j]:
                ax.plot(val[j], yy, mk, ms=12, color=colr, mec="white", mew=1.5, zorder=3)
            else:
                x = max(lim[j], lo * 1.3)
                ax.plot(x, yy, mk, ms=12, mfc="white", mec=colr, mew=2, zorder=3)
                ax.annotate("", xy=(x / 2.2, yy), xytext=(x / 1.15, yy),
                            arrowprops=dict(arrowstyle="-|>", color=colr, lw=1.6), zorder=2)
    ax.set_yticks(range(len(rows)), [LABEL[r[0]] for r in rows])
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel(r"bias in the population fit, in statistical errors ($10^8$ stars)")
    ax.plot([], [], "o", ms=12, color="#2a78d6", label=r"centre $\mu$")
    ax.plot([], [], "s", ms=12, color="#eb6834", label=r"width $\tau$")
    ax.plot([], [], "o", ms=12, mfc="white", mec=MUTED, mew=2, label="upper limit (none detected)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=14)
    ax.tick_params(axis="y", length=0)
    ax.set_title("which compression is accurate enough for $10^8$ stars?")
    fig.tight_layout()
    fig.savefig(FIGURES / "c02_compression_population.pdf")
    plt.close(fig)


def summarise(d):
    sig, bias = population_numbers(d)
    print(f"sigma at N = {d['n_stars']}: mu {sig[0]:.4f}, tau {sig[1]:.4f}")
    num = {}
    for k in METHODS:
        b, e, noise = bias[k]
        at = np.abs(b) / (sig * np.sqrt(d["n_stars"] / 1e8))
        print(f"{k:22s} bias mu {b[0]:+.6f} +- {e[0]:.6f}   tau {b[1]:+.6f} +- {e[1]:.6f}   "
              f"at 1e8: {at[0]:8.1f} {at[1]:8.1f} sigma   noise/sigma {noise[0]:.2f} {noise[1]:.2f}")
        key = MACRO[k]
        lim = (np.abs(b) + 2 * e) / (sig * np.sqrt(d["n_stars"] / 1e8))
        for j, nm in enumerate(("Mu", "Tau")):      # significant: the value; else an upper limit
            num[f"cb{key}{nm}"] = (f"{at[j]:.2g}" if abs(b[j]) > 2 * e[j]
                                   else rf"$<${max(lim[j], 0.01):.0f}" if lim[j] >= 10 else rf"$<${max(lim[j], 0.01):.1g}")
    eff = d["per_star"]["efficiency"]
    num["cbEffMedian"] = f"{np.median(eff):.2f}"
    num["cbEffWeak"] = f"{np.median(eff[d['per_star']['s'] > 0.3]):.2f}"
    num["cbEffBright"] = f"{np.median(eff[d['per_star']['s'] < 0.03]):.2f}"
    print("reweighting efficiency at the truth, median: all", num["cbEffMedian"], "weak", num["cbEffWeak"],
          "bright", num["cbEffBright"])
    num["cbSigmaMu"], num["cbSigmaTau"] = f"{sig[0]:.4f}", f"{sig[1]:.4f}"
    num["cbNStars"], num["cbNReal"] = f"{d['n_stars']:,}".replace(",", r"\,"), str(len(d["fits"]))
    replace_numbers("cb", num)


def main():
    if CACHE.exists() and "--rerun" not in sys.argv and "--quick" not in sys.argv:
        d = pickle.loads(CACHE.read_bytes())
    else:
        d = run(2000, 1) if "--quick" in sys.argv else run(N_STARS, N_REAL)
        if "--quick" not in sys.argv:
            CACHE.write_bytes(pickle.dumps(d))
    figure_per_star(d)
    figure_population(d)
    figure_pareto(d)
    summarise(d)


if __name__ == "__main__":
    main()
